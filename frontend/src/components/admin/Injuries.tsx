import { List, Datagrid, TextField, EditButton, Create, Edit, SimpleForm, TextInput } from 'react-admin';

export const InjuryList = () => (
    <List>
        <Datagrid rowClick="edit">
            <TextField source="id" label="ID" />
            <TextField source="name" label="Название (для UI)" />
            <TextField source="word" label="Метка (в датасете)" />
            <EditButton />
        </Datagrid>
    </List>
);

export const InjuryCreate = () => (
    <Create>
        <SimpleForm>
            <TextInput source="name" label="Название (например, Плечи)" required fullWidth />
            <TextInput source="word" label="Метка (например, Overhead_Mvmt)" required fullWidth />
        </SimpleForm>
    </Create>
);

export const InjuryEdit = () => (
    <Edit>
        <SimpleForm>
            <TextInput source="id" disabled />
            <TextInput source="name" label="Название (для UI)" required fullWidth />
            <TextInput source="word" label="Метка (в датасете)" required fullWidth />
        </SimpleForm>
    </Edit>
);